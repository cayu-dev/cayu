"""CLI adapters for existing authorized control-plane mutations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from urllib.parse import quote

from cayu._validation import (
    require_durable_clean_nonblank,
    require_durable_nonblank,
    require_zoned_time,
)
from cayu.cli._cloud_agent_api import CayuApi, CayuApiError, add_wake_options
from cayu.cli._json_inputs import json_object_file
from cayu.cli._output import OutputRefused, add_output_options, output_destination, terminal_safe
from cayu.cli._read_targets import _positive_seconds


def add_action_target_options(
    parser: argparse.ArgumentParser, *, output_format: str = "table"
) -> None:
    """Add ``--server-url``/``--application`` and the output options (default ``output_format``)."""

    from cayu.cli._cloud_reference import APPLICATION_HELP
    from cayu.cli.diagnostics import DEFAULT_AUTHORIZATION_ENV, DEFAULT_SERVER_URL

    target = parser.add_mutually_exclusive_group()
    target.add_argument(
        "--server-url", help=f"Running server mount URL (default: {DEFAULT_SERVER_URL})."
    )
    target.add_argument("--application", help=APPLICATION_HELP)
    parser.add_argument("--context", type=Path, help="Cloud context file (with --application).")
    parser.add_argument(
        "--authorization-env",
        default=DEFAULT_AUTHORIZATION_ENV,
        help="Environment variable holding the complete Authorization header.",
    )
    parser.add_argument("--timeout-seconds", type=_positive_seconds, default=30.0)
    add_wake_options(parser)
    add_output_options(parser, formats=("json", "table"), default=output_format)


def open_action_api(args: argparse.Namespace) -> CayuApi:
    from cayu.cli.diagnostics import read_authorization, request_cost_endpoint

    if args.application is not None:
        name = require_durable_clean_nonblank(args.application, "application")
        from cayu.cli._cloud_agent_api import open_cloud_agent_api

        return open_cloud_agent_api(
            name,
            context=args.context,
            timeout_seconds=args.timeout_seconds,
            wake_timeout_seconds=args.wake_timeout_seconds,
            offers_wake_option=True,
        )
    if args.context is not None:
        raise ValueError("--context applies only with --application.")
    url = action_server_url(args)
    request_cost_endpoint(url)  # Same canonical HTTPS-or-loopback policy as diagnostics.
    return CayuApi(
        url,
        authorization=read_authorization(args.authorization_env),
        timeout_seconds=args.timeout_seconds,
    )


def require_operation_id(value: str) -> str:
    """Refuse an operation ID a server's Idempotency-Key can't carry."""

    require_durable_clean_nonblank(value, "operation ID")
    if len(value) > 256 or any(ord(c) < 32 or ord(c) > 126 for c in value):
        raise ValueError("Operation ID must be 1-256 printable ASCII characters.")
    return value


def action_server_url(args: argparse.Namespace) -> str:
    """The running server an action without ``--application`` reaches."""

    from cayu.cli.diagnostics import DEFAULT_SERVER_URL

    return args.server_url or DEFAULT_SERVER_URL


def _receipt_identity(value: Any) -> bool:
    from cayu.cli.session import _redact_sensitive

    if not isinstance(value, str):
        return False
    try:
        require_durable_clean_nonblank(value, "receipt identity")
    except ValueError:
        return False
    return _redact_sensitive(value) == value


def _mutation_result(args: argparse.Namespace, body: dict[str, Any], result: Any) -> dict[str, Any]:
    """Validate evidence of success before rendering structural IDs or user content."""

    from cayu.cli.session import _redact_sensitive

    invalid = CayuApiError("outcome_unknown", "The mutation returned an unusable receipt.")
    if not isinstance(result, dict):
        raise invalid
    if args.command == "task":
        if args.task_command == "create":
            if not _receipt_identity(result.get("task_id")):
                raise invalid
            # False when the type's retry key already had this task, so none was made.
            created = result.get("created")
            told = {"created": created} if type(created) is bool else {}
            return {"task_id": result["task_id"], **told}
        if args.task_command == "graph-create":
            task_ids, nodes = result.get("task_ids"), body.get("nodes")
            if (
                not _receipt_identity(result.get("graph_id"))
                or not isinstance(task_ids, dict)
                or not task_ids
                or not isinstance(nodes, list)
                or not all(isinstance(node, dict) for node in nodes)
            ):
                raise invalid
            expected = [node.get("key") for node in nodes]
            if (
                not all(_receipt_identity(key) for key in expected)
                or set(task_ids) != set(expected)
                or not all(_receipt_identity(value) for value in task_ids.values())
                or len(set(task_ids.values())) != len(task_ids)
            ):
                raise invalid
            # These keys are caller-selected node identities, not secret field names.
            return {"graph_id": result["graph_id"], "task_ids": dict(task_ids)}
        if args.task_command == "cancel" and args.task_id is None:
            return _bulk_cancellation_result(result)
        if args.task_command == "replay":
            if not _receipt_identity(result.get("task_id")):
                raise invalid
            return {"task_id": result["task_id"], "replayed_task_id": args.task_id}
        if args.task_command == "delete":
            deleted = result.get("deleted_task_ids")
            if (
                result.get("id") != args.task_id
                or not isinstance(deleted, list)
                or not all(_receipt_identity(item) for item in deleted)
                or args.task_id not in deleted
            ):
                raise invalid
            return {"task_id": args.task_id, "deleted_task_ids": deleted}
        if (
            not _receipt_identity(result.get("id"))
            or result["id"] != args.task_id
            or not _task_action_settled(args.task_command, result)
        ):
            raise invalid
    elif args.knowledge_command == "prune":
        expired = result.get("expired_entries")
        if result.get("dry_run") is not args.dry_run or type(expired) is not int or expired < 0:
            raise invalid
        return {"dry_run": args.dry_run, "expired_entries": expired}
    elif args.knowledge_command == "add":
        if (
            not _receipt_identity(result.get("entry_id"))
            or result.get("status") != body["status"]
            or type(result.get("revision")) is not int
            or result["revision"] < 1
            or type(result.get("created")) is not bool
        ):
            raise invalid
    elif not answers_review(result, args.entry_id, keep=args.knowledge_command == "keep"):
        raise invalid
    elif body.get("reason") is not None and "reason" not in result:
        # An Agent on a Cayu from before reasons: the decision stands, without the reason.
        print(
            "warning: this Agent's Cayu doesn't record review reasons; the decision was "
            "made without it. Deploy it with a newer Cayu to record reasons.",
            file=sys.stderr,
        )
    return _redact_sensitive(result)


def answers_review(result: dict[str, Any], entry_id: str, *, keep: bool) -> bool:
    """Whether ``result`` answers a decision on proposal ``entry_id``. A kept correction
    answers with the entry it corrected, naming the proposal: at its next revision, or
    archived when the proposal asked to retire it."""

    if not _receipt_identity(result.get("entry_id")):
        return False
    if result["entry_id"] == entry_id:
        statuses = ("active",) if keep else ("archived",)
    elif keep and result.get("kept_correction") == entry_id:
        statuses = ("active", "archived")
    else:
        return False
    revision = result.get("revision")
    return result.get("status") in statuses and type(revision) is int and revision >= 1


#: The most text `cayu knowledge add` sends, in UTF-8 bytes; the server's own bound.
KNOWLEDGE_ADD_TEXT_MAX_BYTES = 512 * 1024


def read_knowledge_text(file: Path | None, text: str | None) -> str:
    """An entry's text from ``file`` (``-`` reads standard input) or ``text``, bounded to
    one entry, as `cayu knowledge add` and `cayu knowledge edit` read it."""

    if file is not None:
        if str(file) == "-":
            raw = sys.stdin.buffer.read(KNOWLEDGE_ADD_TEXT_MAX_BYTES + 1)
        else:
            with file.open("rb") as handle:
                raw = handle.read(KNOWLEDGE_ADD_TEXT_MAX_BYTES + 1)
    else:
        # argparse requires the text or --file.
        assert text is not None
        raw = text.encode("utf-8")
    if len(raw) > KNOWLEDGE_ADD_TEXT_MAX_BYTES:
        raise ValueError(
            f"The text is longer than one entry holds ({KNOWLEDGE_ADD_TEXT_MAX_BYTES} bytes)."
        )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        # Only a file's bytes can fail: the text came from a string.
        raise ValueError("--file must hold UTF-8 text.") from None
    return require_durable_nonblank(text, "text")


def knowledge_basis_items(given: Iterable[list[str]]) -> list[dict[str, str]]:
    """The request's basis from each `--basis KIND REFERENCE [FINGERPRINT]`, as `cayu
    knowledge add` and `cayu knowledge edit` read it."""

    basis = []
    for values in given:
        if len(values) not in {2, 3}:
            raise ValueError("--basis takes a kind, a reference and optionally a fingerprint.")
        item = {"kind": values[0], "reference": values[1]}
        if len(values) == 3:
            item["fingerprint"] = values[2]
        basis.append(
            {key: require_durable_clean_nonblank(value, "--basis") for key, value in item.items()}
        )
    return basis


def knowledge_valid_until(given: str) -> str:
    """The request's `valid_until` from `--valid-until TIME`, as `cayu knowledge add` and
    `cayu knowledge edit` read it."""

    return require_zoned_time(given, "--valid-until").isoformat()


def knowledge_addition_body(args: argparse.Namespace) -> dict[str, Any]:
    """The `POST /knowledge` body for `cayu knowledge add`: its text, fields and labels."""

    from cayu.cli.session import _parse_labels

    body: dict[str, Any] = {
        "text": read_knowledge_text(args.file, args.text),
        "labels": _parse_labels(args.label),
        "status": "pending" if args.pending else "active",
    }
    for name in ("kind", "title", "namespace", "source_uri"):
        value = getattr(args, name)
        if value is not None:
            body[name] = require_durable_clean_nonblank(value, f"--{name.replace('_', '-')}")
    basis = knowledge_basis_items(getattr(args, "basis", None) or ())
    if basis:
        body["basis"] = basis
    valid_until = getattr(args, "valid_until", None)
    if valid_until is not None:
        body["valid_until"] = knowledge_valid_until(valid_until)
    return body


def bulk_cancellation_body(args: argparse.Namespace) -> dict[str, Any]:
    """The `POST /tasks/cancellations` body for `cayu task cancel` without a task id."""

    from cayu.cli.session import _parse_labels

    body: dict[str, Any] = {
        key: value
        for key, value in {
            "type": args.type,
            "session_id": args.session,
            "parent_task_id": args.parent,
        }.items()
        if value is not None
    }
    labels = _parse_labels(args.label)
    if labels:
        body["labels"] = labels
    if not body:
        raise ValueError("Give a task id, or --label, --type, --session or --parent.")
    if not 0 <= args.wait <= 60:
        raise ValueError("--wait must be 0 to 60 seconds.")
    body["wait_seconds"] = args.wait
    if args.reason is not None:
        body["reason"] = require_durable_nonblank(args.reason, "--reason")
    return body


def _bulk_cancellation_result(result: dict[str, Any]) -> dict[str, Any]:
    invalid = CayuApiError("outcome_unknown", "The mutation returned an unusable receipt.")
    settled, stopping, refused = (result.get(key) for key in ("settled", "stopping", "refused"))
    if (
        not isinstance(settled, list)
        or not isinstance(stopping, list)
        or not isinstance(refused, list)
        or not isinstance(result.get("has_more"), bool)
        or not all(_receipt_identity(task_id) for task_id in [*settled, *stopping])
        or not all(
            isinstance(item, dict) and _receipt_identity(item.get("task_id")) for item in refused
        )
    ):
        raise invalid
    return {
        "settled": list(settled),
        "stopping": list(stopping),
        "refused": [{"task_id": item["task_id"], "reason": item.get("reason")} for item in refused],
        "has_more": result["has_more"],
    }


def _task_action_settled(command: str, task: dict[str, Any]) -> bool:
    """Whether the task the server returned is in the state the action leaves it in."""

    status = task.get("status")
    if command == "cancel":
        # A running task stays running, marked, until its worker stops.
        return status == "cancelled" or (
            status in {"claimed", "running"}
            and task.get("status_reason")
            in {
                "cancellation_requested",
                "retry_cancellation_requested",
            }
        )
    if command == "resume":
        # Back in the queue, or waiting there for its prerequisites or its group.
        return status in {"pending", "waiting_dependencies", "waiting_group"}
    return status == {"hold": "paused", "block": "blocked"}[command]


def _replay_request(
    api: CayuApi, task_id: str, operation: str | None, *, record: Path
) -> dict[str, Any]:
    """The replay of ``task_id`` to send: the one sent before under this operation ID, or
    the one the agent offers now (its declared type and incarnation proof).

    The task store binds a replay's operation ID to its exact request, proof included, and the
    proof changes once the source task is attached to a session or deleted. So the first
    request is kept (``_replay_record``), and a retry sends it again unchanged: a replay
    whose answer was lost then returns the task it created instead of a conflict. A request
    the server refused outright is dropped, so the next try asks for a fresh offer.
    """

    from cayu.cli._cloud_private_state import write_private_json

    try:
        kept = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        kept = None
    if isinstance(kept, dict) and kept.get("operation_id") == operation:
        return kept
    request = _offered_replay(api, task_id, operation)
    write_private_json(record, request)
    return request


def _replay_record(target: str, task_id: str, operation: str | None) -> Path:
    """Where the replay sent under ``operation`` is kept, per target and task."""

    root = os.environ.get("XDG_STATE_HOME")
    base = Path(root).expanduser() if root else Path.home() / ".local" / "state"
    digest = hashlib.sha256(
        json.dumps([target, task_id, operation], separators=(",", ":")).encode()
    ).hexdigest()
    return base / "cayu" / "task-replays" / f"{digest}.json"


def _offered_replay(api: CayuApi, task_id: str, operation: str | None) -> dict[str, Any]:
    quoted = quote(task_id, safe="")
    offer = api.get(f"/tasks/{quoted}/replay", resource="task")
    if not isinstance(offer, dict) or offer.get("available") is not True:
        reason = offer.get("unavailable_reason") if isinstance(offer, dict) else None
        raise ValueError(
            f"Task {task_id} can't be replayed ({reason or 'unavailable'}). "
            "`cayu task show` has the task."
        )
    task = api.get(f"/tasks/{quoted}", resource="task")
    if not isinstance(task, dict) or not isinstance(task.get("type"), str):
        raise CayuApiError("not_cayu", "The agent returned a task without its type.")
    return {"operation_id": operation, "type": task["type"], "source": offer.get("source")}


def _output_aliases_input(args: argparse.Namespace) -> bool:
    if args.output is None:
        return False
    output = Path(args.output)
    for name in ("file", "input_file", "payload_file", "context", "evidence", "labels", "sqlite"):
        source = getattr(args, name, None)
        if source is None:
            continue
        source = Path(source).expanduser()
        if output.resolve() == source.resolve():
            return True
        if output.exists() and source.exists() and output.samefile(source):
            return True
    return False


def run_action(args: argparse.Namespace) -> int:
    api = None
    try:
        if _output_aliases_input(args):
            print("error: output must not refer to an input file.", file=sys.stderr)
            return 1
        with output_destination(args.output):
            try:
                operation = getattr(args, "operation_id", None)
                if operation is not None:
                    require_operation_id(operation)
                if args.command == "task":
                    command = args.task_command
                    if command == "create":
                        path, body = (
                            "/tasks",
                            {
                                "operation_id": operation,
                                "type": args.type,
                                "input": json_object_file(args.input_file),
                            },
                        )
                    elif command == "graph-create":
                        path, body = "/task-graphs", json_object_file(args.file)
                        body["operation_id"] = operation
                    elif command == "cancel" and args.task_id is None:
                        path, body = "/tasks/cancellations", bulk_cancellation_body(args)
                    elif command == "delete":
                        path = f"/tasks/{quote(args.task_id, safe='')}/delete"
                        body = {"allow_repeat": True} if args.allow_repeat else {}
                    elif command in {"cancel", "resume", "replay"}:
                        path = f"/tasks/{quote(args.task_id, safe='')}/{command}"
                        reason = getattr(args, "reason", None)
                        body = {} if reason is None else {"reason": reason}
                    else:
                        action = "pause" if command == "hold" else command
                        path = f"/tasks/{quote(args.task_id, safe='')}/{action}"
                        body = {
                            "reason": args.reason,
                            "payload": json_object_file(args.payload_file),
                        }
                elif args.knowledge_command == "add":
                    path, body = "/knowledge", knowledge_addition_body(args)
                elif args.knowledge_command == "prune":
                    path, body = "/knowledge/prune", {"dry_run": args.dry_run}
                else:
                    action = {"keep": "approve", "drop": "reject", "archive": "retire"}[
                        args.knowledge_command
                    ]
                    path, body = f"/knowledge/{quote(args.entry_id, safe='')}/{action}", {}
                    if args.reason is not None:
                        body["reason"] = require_durable_nonblank(args.reason, "--reason")
                    if getattr(args, "revision", None) is not None:
                        body["expected_revision"] = args.revision
                if args.command == "task" and path == "/tasks/cancellations":
                    # The route answers once its wait ends; leave room past it.
                    args.timeout_seconds = max(args.timeout_seconds, args.wait + 30)
                api = open_action_api(args)
                replay_record: Path | None = None
                if args.command == "task" and args.task_command == "replay":
                    # The Agent the API resolved to, not the name: two contexts may each have
                    # an Agent of that name.
                    replay_record = _replay_record(api.origin, args.task_id, operation)
                    body = _replay_request(api, args.task_id, operation, record=replay_record)
                try:
                    result = api.mutate(
                        path,
                        body,
                        resource="task" if args.command == "task" else "knowledge",
                        operation_id=operation,
                    )
                except CayuApiError as exc:
                    if replay_record is not None and exc.category == "request_rejected":
                        # The route refused this exact request, so it wasn't admitted: a retry
                        # asks for a fresh offer. Any other failure (unreachable, waking,
                        # credentials, an unknown outcome) may follow an admitted attempt, so
                        # the kept request stays for the retry.
                        replay_record.unlink(missing_ok=True)
                    raise
                payload = {"schema_version": "1", "result": _mutation_result(args, body, result)}
                if operation is not None:
                    payload["operation_id"] = operation
                try:
                    api.ensure_safe_output(payload)
                except CayuApiError:
                    raise CayuApiError(
                        "outcome_unknown", "The mutation returned an unsafe receipt."
                    ) from None
                text = json.dumps(
                    payload,
                    ensure_ascii=False,
                    sort_keys=True,
                    indent=None if args.output_format == "json" else 2,
                )
                print(
                    text if args.output_format == "json" else terminal_safe(text, keep_lines=True)
                )
                return 0
            except (CayuApiError, ValueError, OSError) as exc:
                # Never echo arbitrary file contents or a server body on failure; only the
                # route's own bounded reason and code, which `CayuApi` already vetted.
                error: dict[str, Any] = {}
                if not isinstance(exc, CayuApiError):
                    message = str(exc)
                elif exc.category == "outcome_unknown":
                    message = (
                        "Mutation outcome is unknown; inspect the result and retain the same "
                        "operation ID and input before retrying."
                    )
                else:
                    message = (
                        f"Server refused the request ({exc.category}, HTTP {exc.status_code})"
                        + (f": {exc.detail}" if exc.detail else ".")
                        + (f" ({exc.code})" if exc.code else "")
                    )
                    error = {
                        "category": exc.category,
                        "status_code": exc.status_code,
                        **({"detail": exc.detail} if exc.detail else {}),
                        **({"code": exc.code} if exc.code else {}),
                    }
                if args.output_format == "json":
                    print(
                        json.dumps({"schema_version": "1", "error": {"message": message, **error}})
                    )
                else:
                    print(f"error: {terminal_safe(message)}", file=sys.stderr)
                return 1
    except OutputRefused as exc:
        print(f"error: could not write output: {exc}", file=sys.stderr)
        return 1
    except OSError:
        print(
            "error: could not write command output; inspect the server before retrying a mutation.",
            file=sys.stderr,
        )
        return 1
    finally:
        if api is not None:
            api.close()

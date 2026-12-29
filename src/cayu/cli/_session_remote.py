"""`cayu session start` and `cayu session send` on a running Cayu server or a Cloud Agent.

With ``--application NAME`` they reach the Agent's own Cayu API as the person signed in to
`cayu cloud`, after waking a sleeping Agent: Cayu Cloud opens a short sign-in for them on that
Agent (`cayu.cli._cloud_agent_call.AgentSignIn`), each request carries it, and the Agent's
router adds the person's identity and role, so the Agent records who started the session. A
sign-in lives two minutes; a request already sent keeps its identity however long its run
streams, and the reads after it open a fresh sign-in when the first is about to end. When Cloud
signs no person in to the Agent (it uses its own sign-in, the CLI is signed in with an API key,
or the Cloud predates these sign-ins), they use the Agent's operator login, as the task and
knowledge actions do, and say that the session then names no person. With ``--server-url URL``
they send ``--authorization-env``'s header. `start` sends ``POST /run`` with a session id
chosen here, and `send` sends ``POST /resume`` with a ``Cayu-Mutation-ID``. Each follows the
run's event stream until it ends or ``--wait-seconds`` pass, then reads the session to report
how it ended: completed, waiting for a person (an approval or a question), failed or
interrupted, with the agent's last reply, and for `start` the subject the Agent recorded.

The server runs the work on its own once it is admitted, so leaving early stops nothing.
A retry is safe: `start` again with ``--session-id`` is refused once that session exists,
and `send` again with ``--operation-id`` looks for that id among the session's
``server.mutation.accepted`` events before it sends anything.
"""

from __future__ import annotations

import argparse
import json
import queue
import re
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote
from uuid import uuid4

from cayu.cli._agent_commands import agent_command
from cayu.cli._cloud_agent_api import CayuApi, CayuApiError, CayuApiNotFound, add_wake_options
from cayu.cli._output import add_output_options, note, terminal_safe
from cayu.cli._read_targets import _positive_seconds

if TYPE_CHECKING:
    from cayu.cli._cloud_agent_call import AgentSignIn

CLI_SCHEMA_VERSION = "1"
#: How long a command waits for the run to end, by default.
DEFAULT_WAIT_SECONDS = 600.0
#: Exit code when the run is still going after ``--wait-seconds``, as `timeout` reports it.
EXIT_WAIT_TIMED_OUT = 124
#: How often the session is read once the event stream is gone.
POLL_SECONDS = 2.0
_TERMINAL = frozenset({"completed", "failed", "interrupted"})
# What a Cayu server accepts as a Cayu-Mutation-ID.
_MUTATION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._~-]{0,127}")


def add_remote_target_options(parser: argparse.ArgumentParser, target: Any) -> None:
    """``--application``/``--server-url`` in the ``target`` group, and their options."""

    from cayu.cli._cloud_reference import APPLICATION_HELP

    target.add_argument("--application", metavar="NAME", help=APPLICATION_HELP)
    target.add_argument(
        "--server-url",
        metavar="URL",
        help="A running Cayu server's mount URL, such as `cayu serve`'s http://127.0.0.1:8000.",
    )
    parser.add_argument(
        "--context",
        type=Path,
        metavar="PATH",
        help="With --application: the private Cayu Cloud context JSON (`cayu cloud --context`).",
    )
    parser.add_argument(
        "--authorization-env",
        default="CAYU_API_AUTHORIZATION",
        metavar="NAME",
        help="With --server-url: the environment variable holding the Authorization header.",
    )
    parser.add_argument(
        "--wait-seconds",
        type=_positive_seconds,
        default=None,
        metavar="SECONDS",
        help=(
            "With --application or --server-url: how long to wait for the run to end "
            f"(default: {DEFAULT_WAIT_SECONDS:.0f}). It goes on after that; the command "
            f"then exits {EXIT_WAIT_TIMED_OUT} and says how to read the session."
        ),
    )
    parser.add_argument(
        "--timeout-seconds",
        type=_positive_seconds,
        default=30.0,
        metavar="SECONDS",
        help="With --application or --server-url: the bound on each request (default: 30).",
    )
    add_wake_options(parser)


def add_session_send_parser(commands: Any) -> None:
    send = commands.add_parser(
        "send",
        help="Send a message to a session of a deployed Agent and print its answer.",
        description=(
            "Continue a session with a message (`POST /resume`) on a Cayu Cloud Agent "
            "(--application NAME) or a running Cayu server (--server-url URL), wait for the "
            "run to end and print how it ended and the agent's reply. With --application it "
            "sends the message as the person signed in to `cayu cloud`, through the Agent's "
            "Cayu Cloud sign-in (only the Agent's developers and admins may), and wakes a "
            "sleeping Agent first; an Agent on its own sign-in, or an API key, gets the "
            "Agent's operator login instead, and the command says so. Exits 0 when "
            "the run completed or waits for a person (an approval or a question; `cayu "
            "inbox` answers it), 1 when it failed or was interrupted or the message was "
            f"refused, and {EXIT_WAIT_TIMED_OUT} when it is still running after "
            "--wait-seconds. If the answer is lost, run the same command again with the "
            "--operation-id it printed: the message is sent only if the session has no "
            "record of it."
        ),
    )
    send.add_argument("session_id", help="The session to continue (its public id).")
    send.add_argument("--message", required=True, help="The message to send.")
    send.add_argument(
        "--operation-id",
        type=_operation_id,
        metavar="ID",
        help=(
            "This message's idempotency key (default: a generated one, printed when the "
            "answer is lost). Repeating it never sends the message twice."
        ),
    )
    target = send.add_mutually_exclusive_group(required=True)
    add_remote_target_options(send, target)
    add_output_options(send, formats=("json", "table"), default="table")


def is_remote(args: argparse.Namespace) -> bool:
    return args.application is not None or args.server_url is not None


def refuse_remote_options_locally(args: argparse.Namespace) -> None:
    """A local start takes none of the options that only name or bound a remote one."""

    if args.context is not None:
        raise ValueError("--context applies only with --application.")
    if args.wait_seconds is not None:
        raise ValueError("--wait-seconds applies only with --application or --server-url.")


def run_remote_session(args: argparse.Namespace) -> int:
    """`cayu session start|send` with ``--application`` or ``--server-url``."""

    command = args.session_command
    # `run_session` refused an --output that would overwrite the Cloud login before it
    # opened the output.
    try:
        payload, exit_code = _remote(args)
    except _Unconfirmed as exc:
        _render_error(args, str(exc), exc.error, extra=exc.extra)
        return 1
    except CayuApiError as exc:
        _render_error(args, str(exc), exc)
        return 1
    except (ValueError, OSError) as exc:
        _render_error(args, str(exc), None)
        return 1
    if args.output_format == "json":
        print(json.dumps({"schema_version": CLI_SCHEMA_VERSION, **payload}, sort_keys=True))
        return exit_code
    session_id = terminal_safe(str(payload["session"]["id"]))
    status = terminal_safe(str(payload["session"]["status"]))
    verb = "Started session" if command == "start" else "Sent the message to session"
    outcome = payload["outcome"]
    if outcome == "timed_out":
        print(
            f"{verb} {session_id}; it is still {status} after "
            f"{payload['waited_seconds']:g}s and goes on. `{terminal_safe(payload['next'])}` "
            "shows where it is."
        )
        return exit_code
    print(f"{verb} {session_id}; it is {status}.")
    if payload["reply"] is not None:
        print(terminal_safe(payload["reply"], keep_lines=True))
    if payload.get("reply_error") is not None:
        note(payload["reply_error"])
    if payload["failure"] is not None:
        print(f"It failed: {terminal_safe(payload['failure'])}", file=sys.stderr)
    elif outcome == "interrupted":
        print("It was interrupted.", file=sys.stderr)
    elif outcome == "waiting":
        what = ", ".join(terminal_safe(str(action["title"])) for action in payload["waiting_on"])
        print(
            f"It waits{f' for a person ({what})' if what else ''}: "
            f"`{terminal_safe(payload['next'])}`."
        )
    return exit_code


class _Unconfirmed(RuntimeError):
    """The server didn't confirm a request it may have admitted."""

    def __init__(self, message: str, error: CayuApiError, extra: dict[str, str]) -> None:
        super().__init__(message)
        self.error = error
        self.extra = extra


def _remote(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    from cayu.cli._control_plane_actions import open_action_api

    if args.session_command == "start":
        if args.subject is not None:
            raise ValueError(
                "--subject applies to a local start; a deployed Agent runs the session as "
                "the login the CLI sends."
            )
        if args.script:
            raise ValueError(
                "--scripted-reply and --scripted-tool-call apply to a local start; a deployed "
                "Agent answers with its own provider."
            )
    wait_seconds = DEFAULT_WAIT_SECONDS if args.wait_seconds is None else args.wait_seconds
    if args.application is None:
        api, login = open_action_api(args), _Login(None)
    else:
        api, login = open_cloud_agent(
            args.application,
            context=args.context,
            timeout_seconds=args.timeout_seconds,
            wake_timeout_seconds=args.wake_timeout_seconds,
        )
    try:
        if login.signed_in_as == "operator" and args.output_format != "json":
            note(
                "Signed in with the Agent's operator login, so the session names no person: "
                f"{login.reason}."
            )
        return _converse(args, api, wait_seconds, login)
    finally:
        try:
            api.close()
        finally:
            if login.sign_in is not None:
                login.sign_in.close()


class _Login:
    """How the command signed in to the Agent: as the person signed in to Cayu Cloud
    (``person``, with their ``role`` for the Agent), with the Agent's operator login
    (``operator``, and the ``reason`` no person could be signed in), or, on a server by URL,
    with whatever ``--authorization-env`` holds (``None``)."""

    def __init__(
        self,
        signed_in_as: str | None,
        *,
        role: str | None = None,
        reason: str | None = None,
        sign_in: AgentSignIn | None = None,
    ) -> None:
        self.signed_in_as = signed_in_as
        self.role = role
        self.reason = reason
        self.sign_in = sign_in


def open_cloud_agent(
    application: str,
    *,
    context: Path | None,
    timeout_seconds: float,
    wake_timeout_seconds: float,
) -> tuple[CayuApi, _Login]:
    """The Cloud Agent's Cayu API as the person signed in to `cayu cloud`, through the
    Agent's Cloud sign-in; with its operator login when Cloud signs no person in to it."""

    from cayu._validation import require_durable_clean_nonblank
    from cayu.cli._cloud_agent_api import cloud_agent_api, cloud_agent_person_api
    from cayu.cli._cloud_agent_call import AgentSignIn, sign_in_not_offered
    from cayu.cli._cloud_api import CloudApiError
    from cayu.cli._cloud_auth import CloudAuthError
    from cayu.cli.cloud import CloudCommandError, cloud_client, resolve_application_id

    name = require_durable_clean_nonblank(application, "application")
    options: dict[str, Any] = {
        "timeout_seconds": timeout_seconds,
        "wake_timeout_seconds": wake_timeout_seconds,
        "offers_wake_option": True,
    }
    try:
        client = cloud_client(context=context, timeout_seconds=timeout_seconds)
        application_id = resolve_application_id(client, name)
    except (CloudApiError, CloudAuthError, CloudCommandError) as exc:
        raise CayuApiError(exc.category, str(exc)) from None
    try:
        sign_in = AgentSignIn(client, application_id)
    except CloudAuthError as exc:
        raise CayuApiError(exc.category, str(exc)) from None
    except CloudApiError as exc:
        reason = sign_in_not_offered(exc)
        if reason is None:
            raise CayuApiError(exc.category, str(exc), status_code=exc.status_code) from None
        api = cloud_agent_api(client, application_id, **options)
        return api, _Login("operator", reason=reason)
    try:
        api = cloud_agent_person_api(client, application_id, sign_in, **options)
    except BaseException:
        sign_in.close()
        raise
    return api, _Login("person", role=sign_in.role, sign_in=sign_in)


def _converse(
    args: argparse.Namespace, api: CayuApi, wait_seconds: float, login: _Login
) -> tuple[dict[str, Any], int]:
    starting = args.session_command == "start"
    headers: dict[str, str] = {}
    operation: str | None = None
    if starting:
        session_id = args.session_id or f"session-{uuid4().hex}"
        body: dict[str, Any] = {
            "prompt": args.message,
            "agent": args.agent,
            "session_id": session_id,
            "labels": dict(args.label),
        }
        if args.title is not None:
            body["title"] = args.title
        path, resource = "/run", "session start"
    else:
        session_id = args.session_id
        operation = args.operation_id or f"cli-session-send-{uuid4().hex}"
        headers["Cayu-Mutation-ID"] = operation
        body = {"session_id": session_id, "prompt": args.message}
        path, resource = "/resume", "session message"
    run = _Run()
    deadline: float | None = None
    earlier = (
        _admitted_interaction(api, session_id, operation)
        if not starting and args.operation_id is not None
        else None
    )
    if earlier is not None:
        note(
            f"Session {session_id} already has the message sent with operation ID "
            f"{operation}; it isn't sent again."
        )
        run.interaction_id = earlier or None
        deadline = time.monotonic() + wait_seconds
    else:
        frames = _Frames(api.post_event_stream(path, body, resource=resource, headers=headers))
        try:
            while True:
                if run.admitted:
                    if deadline is None:
                        # The wait is for the run: it starts once the server admitted it.
                        deadline = time.monotonic() + wait_seconds
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    frame = frames.next(remaining)
                else:
                    # Until then the request's own timeouts and the wake wait bound it.
                    frame = frames.next(None)
                if frame is _QUIET:
                    break
                if frame is _END:
                    run.ended = True
                    break
                run.observe(frame)
        except CayuApiError as exc:
            if exc.category == "stream_lost" and run.admitted:
                pass  # The server goes on; the session says how the run ends.
            elif exc.category in {"outcome_unknown", "stream_lost"}:
                raise _unconfirmed(args, exc, session_id, operation) from None
            elif starting and exc.status_code == 409 and _exists(api, session_id):
                raise CayuApiError(
                    exc.category,
                    f"Session {session_id} already exists, so nothing was started. If an "
                    f"earlier start lost its answer, `{_follow_up(args, 'show', session_id)}` "
                    "shows it.",
                    status_code=exc.status_code,
                ) from None
            elif exc.code == "role_forbidden" and login.signed_in_as == "person":
                raise CayuApiError(
                    exc.category,
                    "The Agent lets only its developers and admins "
                    f"{'start' if starting else 'continue'} a session this way, and you are "
                    f"signed in to it as {login.role}. Nothing was "
                    f"{'started' if starting else 'sent'}.",
                    status_code=exc.status_code,
                    code=exc.code,
                ) from None
            elif not starting and exc.status_code == 409:
                # Running, or waiting on an approval or a question: it takes no message now.
                raise CayuApiError(
                    exc.category,
                    f"{exc} `{_follow_up(args, 'inbox', session_id)}` shows what it waits on.",
                    status_code=exc.status_code,
                    detail=exc.detail,
                    code=exc.code,
                ) from None
            else:
                raise
        if not run.admitted:
            raise _unconfirmed(
                args,
                CayuApiError("outcome_unknown", "The server sent no event."),
                session_id,
                operation,
            )
        if run.session_id is not None:
            session_id = run.session_id
    if deadline is None:
        deadline = time.monotonic() + wait_seconds
    # The server has the session or the message now: a failure from here on must say so,
    # with the ids a retry needs, or a rerun would start a second session or send twice.
    try:
        session, outcome, waiting = _settle(api, session_id, run, deadline)
    except (CayuApiError, ValueError) as exc:
        raise _admitted(args, exc, session_id, operation) from None
    failure = None
    if outcome == "failed":
        failure = run.failure or _failure(api, session_id)
    reply = reply_error = None
    if outcome != "timed_out" and run.interaction_id is not None:
        try:
            reply = _reply(api, session_id, run.interaction_id)
        except CayuApiError as exc:
            # How the run ended is known; only its text is missing.
            reply_error = (
                f"The reply couldn't be read ({exc}); "
                f"`{_follow_up(args, 'transcript', session_id)}` shows it."
            )
    payload: dict[str, Any] = {
        "where": "cloud" if args.application is not None else "server",
        "session": {
            "id": session.get("id", session_id),
            "status": session.get("status"),
            "agent_name": session.get("agent_name"),
            "provider_name": session.get("provider_name"),
            "model": session.get("model"),
            "labels": session.get("labels") if isinstance(session.get("labels"), dict) else {},
            "created_at": session.get("created_at"),
        },
        "outcome": outcome,
        "reply": reply,
        "reply_error": reply_error,
        "waiting_on": waiting,
        "failure": failure,
        "next": (
            _follow_up(args, "inbox", session_id)
            if outcome == "waiting"
            else _follow_up(args, "show", session_id)
        ),
    }
    if args.application is not None:
        payload["signed_in_as"] = login.signed_in_as
        payload["role"] = login.role
    if starting:
        # Who the Agent recorded as starting it, as it recorded it: the person's id, or the
        # operator login's name when the command signed in with that.
        payload.update(subject=_recorded_subject(session), scripted=False)
    else:
        payload["operation_id"] = operation
    if outcome == "timed_out":
        payload["waited_seconds"] = wait_seconds
    try:
        api.ensure_safe_output(payload)
    except CayuApiError as exc:
        raise _admitted(args, exc, session_id, operation) from None
    exit_code = {"completed": 0, "waiting": 0, "timed_out": EXIT_WAIT_TIMED_OUT}.get(outcome, 1)
    return payload, exit_code


_END = object()
_QUIET = object()


class _Frames:
    """Read an event stream on a thread, so the wait can end between frames.

    A quiet stream (a Cayu server sends a heartbeat about every 15 seconds) would otherwise
    hold the command past its deadline. A stream left unread when the wait ends stays with
    the thread, which ends when the API's connection closes or the process exits.
    """

    def __init__(self, stream: Iterator[dict[str, Any] | None]) -> None:
        self._queue: queue.Queue[object] = queue.Queue()
        thread = threading.Thread(target=self._pump, args=(stream,), daemon=True)
        thread.start()

    def _pump(self, stream: Iterator[dict[str, Any] | None]) -> None:
        try:
            for frame in stream:
                if frame is not None:
                    self._queue.put(frame)
        except BaseException as exc:
            self._queue.put(exc)
        else:
            self._queue.put(_END)

    def next(self, timeout: float | None) -> Any:
        """The next event, ``_END`` when the stream ended, ``_QUIET`` after ``timeout``;
        raises what the stream raised."""

        try:
            item = self._queue.get(timeout=timeout)
        except queue.Empty:
            return _QUIET
        if isinstance(item, BaseException):
            raise item
        return item


class _Run:
    """What the run's event stream said: that it was admitted, its interaction, how it ended."""

    def __init__(self) -> None:
        self.admitted = False
        self.ended = False
        self.session_id: str | None = None
        self.interaction_id: str | None = None
        self.failure: str | None = None

    def observe(self, frame: dict[str, Any] | None) -> None:
        from cayu.cli._session_start import _failure_text

        if frame is None:
            return
        data = frame["data"] if isinstance(frame.get("data"), dict) else {}
        if frame["event"] == "error":
            if data.get("code") == "runtime_failed" and isinstance(data.get("error"), str):
                self.failure = data["error"]
            return
        self.admitted = True
        if self.session_id is None and isinstance(data.get("session_id"), str):
            self.session_id = data["session_id"]
        if self.interaction_id is None and isinstance(data.get("interaction_id"), str):
            self.interaction_id = data["interaction_id"]
        if data.get("type") == "session.failed":
            payload = data.get("payload")
            error = payload.get("error") if isinstance(payload, dict) else None
            self.failure = _failure_text(error)


def _settle(
    api: CayuApi, session_id: str, run: _Run, deadline: float
) -> tuple[dict[str, Any], str, list[dict[str, Any]]]:
    """Read the session until the run ended or the deadline passed.

    A session that waits for a person has pending actions: an approval leaves it
    ``interrupted`` and a question ``pending``. A run that ended with the session
    ``pending`` and no action waits on something else, such as an external event.
    """

    session: dict[str, Any] | None = None
    told = False
    while True:
        try:
            session = _session(api, session_id)
            status = session.get("status")
            if status in {"pending", "interrupted"}:
                waiting = _waiting_on(api, session_id)
                if waiting or (run.ended and status == "pending"):
                    return session, "waiting", waiting
            if status in _TERMINAL:
                return session, str(status), []
        except CayuApiError as exc:
            if not exc.transient:
                raise
            if not told:
                note(f"{exc} Reading session {session_id} again.")
                told = True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if session is None:
                raise CayuApiError(
                    "timeout", f"Session {session_id} couldn't be read before the wait ran out."
                )
            return session, "timed_out", []
        time.sleep(min(POLL_SECONDS, remaining))


def _session(api: CayuApi, session_id: str) -> dict[str, Any]:
    try:
        answer = api.get(f"/sessions/{quote(session_id, safe='')}", resource="session")
    except CayuApiNotFound:
        raise ValueError(f"Session not found: {session_id}") from None
    if not isinstance(answer, dict):
        raise CayuApiError("not_cayu", "The server answered the session without a JSON object.")
    return answer


def _recorded_subject(session: dict[str, Any]) -> str | None:
    """The subject the Agent verified when the session started (``invocation.origin``)."""

    invocation = session.get("invocation")
    origin = invocation.get("origin") if isinstance(invocation, dict) else None
    subject = origin.get("subject") if isinstance(origin, dict) else None
    return subject if isinstance(subject, str) else None


def _exists(api: CayuApi, session_id: str) -> bool:
    """Whether the session exists: what a ``POST /run`` conflict on its id means."""

    try:
        _session(api, session_id)
    except (ValueError, CayuApiError):
        return False
    return True


def _waiting_on(api: CayuApi, session_id: str) -> list[dict[str, Any]]:
    answer = api.get(
        "/pending-actions",
        query={"session_id": session_id, "limit": "20"},
        resource="pending actions",
    )
    actions = answer.get("actions") if isinstance(answer, dict) else None
    return [
        {
            "kind": action.get("kind"),
            "title": str(action.get("title") or action.get("kind")),
            "tool_name": action.get("tool_name"),
        }
        for action in actions or []
        if isinstance(action, dict)
    ]


def _events(api: CayuApi, session_id: str, event_type: str, limit: int) -> list[dict[str, Any]]:
    answer = api.get(
        f"/sessions/{quote(session_id, safe='')}/events",
        query={"event_type": event_type, "order_by": "sequence_desc", "limit": str(limit)},
        resource="session events",
    )
    events = answer.get("events") if isinstance(answer, dict) else None
    return [event for event in events or [] if isinstance(event, dict)]


def _admitted_interaction(api: CayuApi, session_id: str, operation: str | None) -> str | None:
    """The interaction a message sent under ``operation`` started, ``""`` when the session
    admitted it without naming one, and ``None`` when it has no record of it."""

    try:
        accepted = _events(api, session_id, "server.mutation.accepted", 1000)
    except CayuApiNotFound:
        raise ValueError(f"Session not found: {session_id}") from None
    for event in accepted:
        payload = event.get("payload")
        if isinstance(payload, dict) and payload.get("mutation_id") == operation:
            interaction = event.get("interaction_id")
            return interaction if isinstance(interaction, str) else ""
    return None


def _failure(api: CayuApi, session_id: str) -> str:
    from cayu.cli._session_start import _failure_text

    try:
        failed = _events(api, session_id, "session.failed", 1)
    except CayuApiError:
        failed = []
    payload = failed[0].get("payload") if failed else None
    return _failure_text(payload.get("error") if isinstance(payload, dict) else None)


def _reply(api: CayuApi, session_id: str, interaction_id: str) -> str | None:
    """The text of the agent's last message in the run's interaction, if it has one."""

    path = f"/sessions/{quote(session_id, safe='')}/transcript"
    query = {"interaction_id": interaction_id, "role": "assistant", "limit": "100"}
    answer = api.get(path, query=query, resource="session transcript")
    total = answer.get("total_messages") if isinstance(answer, dict) else None
    messages = answer.get("messages") if isinstance(answer, dict) else None
    if type(total) is int and isinstance(messages, list) and total > len(messages):
        answer = api.get(
            path, query={**query, "offset": str(total - 1), "limit": "1"}, resource=path
        )
        messages = answer.get("messages") if isinstance(answer, dict) else None
    for message in reversed(messages if isinstance(messages, list) else []):
        parts = message.get("content") if isinstance(message, dict) else None
        text = "".join(
            part["text"]
            for part in parts or []
            if isinstance(part, dict)
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
        )
        if text.strip():
            return text
    return None


def _target_arguments(args: argparse.Namespace) -> list[str]:
    if args.application is not None:
        arguments = ["--application", args.application]
        if args.context is not None:
            arguments += ["--context", str(args.context)]
        return arguments
    arguments = ["--server-url", args.server_url]
    if args.authorization_env != "CAYU_API_AUTHORIZATION":
        arguments += ["--authorization-env", args.authorization_env]
    return arguments


def _follow_up(args: argparse.Namespace, kind: str, session_id: str) -> str:
    # `cayu inbox` reads a Cloud Agent or the local project, not a server by URL; for one,
    # `cayu session show` lists what the session waits on.
    if kind == "inbox" and args.application is not None:
        command = ["cayu", "inbox", "list", "--session", session_id]
    elif kind == "transcript":
        command = ["cayu", "session", "transcript", session_id, "--include-content"]
    else:
        command = ["cayu", "session", "show", session_id]
    return agent_command([*command, *_target_arguments(args)])


def _unconfirmed(
    args: argparse.Namespace, error: CayuApiError, session_id: str, operation: str | None
) -> _Unconfirmed:
    show = _follow_up(args, "show", session_id)
    if args.session_command == "start":
        return _Unconfirmed(
            f"The server didn't confirm that session {session_id} started; it may have. "
            f"`{show}` shows whether it did. Running this command again with --session-id "
            f"{session_id} can't start a second session.",
            error,
            {"session_id": session_id},
        )
    assert operation is not None
    return _Unconfirmed(
        f"The server didn't confirm the message to session {session_id}; it may have been "
        f"sent. Run the same command again with --operation-id {operation}: it sends the "
        "message only if the session has no record of it.",
        error,
        {"session_id": session_id, "operation_id": operation},
    )


def _admitted(
    args: argparse.Namespace, error: Exception, session_id: str, operation: str | None
) -> _Unconfirmed:
    """A failure after the server admitted the run: name what it has, so nobody repeats it."""

    show = _follow_up(args, "show", session_id)
    reason = str(error).rstrip(".")
    api_error = error if isinstance(error, CayuApiError) else CayuApiError("unreadable", reason)
    if args.session_command == "start":
        return _Unconfirmed(
            f"Session {session_id} started, but reading it failed: {reason}. Don't start it "
            f"again: `{show}` shows how it goes.",
            api_error,
            {"session_id": session_id},
        )
    assert operation is not None
    return _Unconfirmed(
        f"The message reached session {session_id} (operation ID {operation}), but reading "
        f"the session failed: {reason}. Don't send it again: `{show}` shows how it goes; "
        f"running the command again with --operation-id {operation} won't send it twice.",
        api_error,
        {"session_id": session_id, "operation_id": operation},
    )


def _render_error(
    args: argparse.Namespace,
    message: str,
    error: CayuApiError | None,
    *,
    extra: dict[str, str] | None = None,
) -> None:
    if args.output_format != "json":
        print(f"error: {terminal_safe(message)}", file=sys.stderr)
        return
    code = "SESSION_START_FAILED" if args.session_command == "start" else "SESSION_SEND_FAILED"
    details: dict[str, Any] = {"code": code, "message": message, **(extra or {})}
    if error is not None:
        details["category"] = error.category
        if error.status_code is not None:
            details["status_code"] = error.status_code
    print(json.dumps({"schema_version": CLI_SCHEMA_VERSION, "error": details}, sort_keys=True))


def _operation_id(value: str) -> str:
    if not _MUTATION_ID.fullmatch(value):
        raise argparse.ArgumentTypeError(
            "an operation ID is 1-128 letters, digits and . _ ~ -, starting with a letter or digit"
        )
    return value

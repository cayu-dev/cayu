"""How the runtime answers a call to a tool a controller's fork simulates.

``simulated_call`` is the one test every path uses: planning, the fail-closed
recovery planner, ``ToolInvocation.execute``, replay election and round
recovery. A call is simulated when the session's runtime-owned record names
its tool and the agent registers the tool. A simulated call is never run and
its policy is never asked. What production would do is still decided
statically: a call production refuses before running (invalid arguments, or a
tool the agent's policy always denies) gets production's blocked terminal,
marked simulated. Every other simulated call gets the simulated result. Each
terminal carries the tool's static policy coverage, so a reader can tell when
production would have asked a person or decided per call.
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import logging
import os
import threading
from collections.abc import Awaitable, Callable, Mapping
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from cayu._validation import copy_json_value
from cayu.events import Event, EventType
from cayu.runtime import _runtime_records as runtime_records
from cayu.runtime._tool_round_staging import tool_result_as_published
from cayu.sessions._fork_simulation import fork_simulated_tools, fork_stand_in_tools
from cayu.sessions.records import Session
from cayu.tools._policy_evidence import ToolPolicyEvidence
from cayu.tools.base import Tool, ToolResult
from cayu.tools.policy import ToolPolicyDecision, ToolPolicyResult

#: Which source a simulated call's terminal came from. ``blocked`` is production's
#: refusal of a call it would never run; ``author_stand_in`` the tool's trusted stand-in.
SimulationSource = Literal["author_stand_in", "not_carried_out", "blocked"]

#: What the agent's tool policy decides about the tool, read statically: ``allowed``
#: and ``denied`` are certain; ``approval_required`` means a person approves each
#: call; ``conditional`` and ``unknown`` mean production decides per call.
PolicyCoverage = Literal["allowed", "denied", "approval_required", "conditional", "unknown"]

#: Start-event and terminal fields that mark a simulated call.
SIMULATED_FIELD = "simulated"
SIMULATED_BY_FIELD = "simulated_by"
POLICY_COVERAGE_FIELD = "policy_coverage"

AUTHOR_STAND_IN: SimulationSource = "author_stand_in"
NOT_CARRIED_OUT: SimulationSource = "not_carried_out"
BLOCKED: SimulationSource = "blocked"
NOT_CARRIED_OUT_CONTENT = (
    "This call was recorded and not carried out: the tool is simulated in this fork."
)


@dataclass(frozen=True, slots=True)
class SimulatedCall:
    """What the runtime knows about one simulated call without running or asking anything."""

    policy_coverage: PolicyCoverage
    #: Production's refusal of a call it never runs (invalid arguments, a denied tool), or None.
    refusal: ToolPolicyResult | None
    #: Whether the fork's record lets the tool's trusted stand-in answer the call.
    stand_in: bool = False

    def fields(self, source: SimulationSource) -> dict[str, Any]:
        """The marks a terminal of this call carries."""

        return {
            SIMULATED_FIELD: True,
            SIMULATED_BY_FIELD: source,
            POLICY_COVERAGE_FIELD: self.policy_coverage,
        }


def session_simulated_tools(session: Session) -> frozenset[str]:
    """The tools ``session`` simulates; empty unless it is a simulating controller's fork."""

    return fork_simulated_tools(session.metadata)


def session_stand_in_tools(session: Session) -> frozenset[str]:
    """The simulated tools whose stand-in answers their calls in ``session``."""

    return fork_stand_in_tools(session.metadata)


def simulated_call(
    session: Session,
    registered_agent: runtime_records.RegisteredAgentState,
    tool_call: runtime_records.ToolCallRequest,
) -> SimulatedCall | None:
    """Whether ``tool_call`` is simulated in ``session``, and what production would decide.

    Simulated when the session's runtime-owned record names the tool and the
    agent registers it; a tool a later release dropped takes the unregistered
    path, as in any session. The arguments are validated as ``execute``
    validates them, and the policy's coverage is read statically.
    """

    if tool_call.name not in session_simulated_tools(session):
        return None
    registered = registered_agent.executable_tool(tool_call.name)
    if registered is None:
        return None
    from cayu.runtime._tool_invocation.admission import _registered_tool_argument_error
    from cayu.runtime.manifest import _tool_policy_coverage

    coverage = _tool_policy_coverage(
        registered_agent.tool_policy, tool_call.name, registered.schema
    )
    argument_error = _registered_tool_argument_error(
        registered,
        tool_call.arguments,
        arguments_state=tool_call.arguments_state,
    )
    refusal: ToolPolicyResult | None = None
    if argument_error is not None:
        refusal = ToolPolicyResult(
            decision=ToolPolicyDecision.DENY,
            reason=argument_error,
            metadata={"reason": "invalid_arguments"},
        )
    elif coverage == "denied":
        refusal = ToolPolicyResult(
            decision=ToolPolicyDecision.DENY,
            reason=f"Tool denied by policy: {tool_call.name}",
        )
    return SimulatedCall(
        policy_coverage=coverage,
        refusal=refusal,
        stand_in=tool_call.name in session_stand_in_tools(session),
    )


def simulated_in(
    session: Session, registered_agent: runtime_records.RegisteredAgentState
) -> Callable[[Any], bool]:
    """A test over a round's pending calls: whether ``simulated_call`` names each one.

    For the continuations' checks of a call that started without a terminal: a
    simulated call ran nothing, so it is answered again, never handed to a person.
    """

    if not session_simulated_tools(session):
        return lambda _pending: False
    from cayu.runtime._approval_support import tool_call_request_from_pending

    return lambda pending: (
        simulated_call(session, registered_agent, tool_call_request_from_pending(pending))
        is not None
    )


def simulated_policy_result(call: SimulatedCall) -> ToolPolicyResult:
    """The round plan's decision for a simulated call; its policy is never asked.

    A call production refuses before running (invalid arguments, a tool the
    policy always denies) is planned as denied, as production plans it, so it
    adds no taint to the round's later calls. Any other is allowed: it runs
    nothing, so nobody approves it. A policy can have effects of its own, such
    as consuming a preauthorization, so it is not consulted even to preview.
    """

    if call.refusal is not None:
        return call.refusal
    return ToolPolicyResult(
        decision=ToolPolicyDecision.ALLOW,
        reason="Simulated in this fork: the tool does not run.",
        metadata={SIMULATED_FIELD: True, POLICY_COVERAGE_FIELD: call.policy_coverage},
    )


def simulated_refusal(
    call: SimulatedCall,
    refusal: ToolPolicyResult,
    *,
    tool_name: str,
    registered_tool: runtime_records.RegisteredTool,
    secret_resolution_scope: Literal["static", "dynamic", "unknown"],
) -> tuple[ToolResult, dict[str, Any]]:
    """Production's blocked result for a refused simulated call, and its terminal fields.

    Built the way ``execute`` builds a denial, with argument-derived text
    removed unless the arguments may be published, and marked simulated.
    """

    from cayu.runtime import _approval_support as approval_support
    from cayu.runtime import _tool_execution as tool_execution
    from cayu.runtime._tool_invocation.admission import policy_denial_payload_fields
    from cayu.tools.base import _TOOL_POLICY_DENIAL_SOURCE

    public = (
        refusal
        if refusal.metadata.get("reason") == "invalid_arguments"
        else approval_support.public_policy_denial_result(
            secret_resolution_scope=secret_resolution_scope,
            policy_result=refusal,
            publish_arguments=registered_tool.publish_arguments,
            tool_schema=registered_tool.schema,
        )
    )
    reason = tool_execution.policy_denial_reason(public)
    return tool_execution.blocked_tool_result(public, reason=reason), {
        **policy_denial_payload_fields(
            tool_name=tool_name,
            denied_by=_TOOL_POLICY_DENIAL_SOURCE,
            decision=public.decision.value,
            reason=reason,
            metadata=public.metadata,
        ),
        **call.fields(BLOCKED),
    }


# Stand-ins compute only from their arguments, so more of them at once than the
# CPUs add nothing. The bound is the process's: threads are a process resource,
# shared by every app and fork in it. Each stand-in gets a daemon thread of its
# own, so one that never returns can't keep the process from exiting.
STAND_IN_CAPACITY = os.cpu_count() or 1
# The most of them one session may hold at once: half, so one fork whose
# stand-ins never return can't take every thread from the others.
STAND_IN_SESSION_SHARE = max(1, STAND_IN_CAPACITY // 2)
_stand_in_slots = threading.BoundedSemaphore(STAND_IN_CAPACITY)
_stand_in_lock = threading.Lock()
_held_by_session: dict[str, int] = {}
# Sessions told about once that their share is held, until one of theirs starts again.
_share_logged: set[str] = set()
_abandoned_stand_ins = 0
_capacity_logged = False
# How often a stand-in waiting for a free thread looks again.
_SLOT_POLL_SECONDS = 0.01

_logger = logging.getLogger(__name__)


def stand_in_threads() -> dict[str, int]:
    """The process's stand-in threads: the capacity, and how many overran and still run."""

    with _stand_in_lock:
        return {"capacity": STAND_IN_CAPACITY, "abandoned": _abandoned_stand_ins}


def _failed_stand_in(reason: str, **detail: int) -> tuple[ToolResult, SimulationSource]:
    # Never the exception's text: a stand-in may have been handed a secret.
    return (
        ToolResult(
            content="The tool's stand-in could not answer; nothing was carried out.",
            structured={
                "status": "simulated",
                "source": AUTHOR_STAND_IN,
                "error": reason,
                **detail,
            },
            is_error=True,
        ),
        AUTHOR_STAND_IN,
    )


async def _free_slot(deadline: float) -> bool:
    """Take one of the process's stand-in threads, waiting until ``deadline`` at most."""

    loop = asyncio.get_running_loop()
    while not _stand_in_slots.acquire(blocking=False):
        if loop.time() >= deadline:
            return False
        await asyncio.sleep(_SLOT_POLL_SECONDS)
    return True


class _StandInRaised(Exception):
    """A stand-in raised: what crosses the thread boundary instead of its exception."""


def _run_stand_in(
    stand_in: Any,
    arguments: Any,
    context: contextvars.Context,
    answer: Future[Any],
    abandoned: threading.Event,
    hold: _Hold,
    result_limit_bytes: int,
    terminal_limit_bytes: int | None,
    inline_policy: Any,
) -> None:
    global _abandoned_stand_ins
    raised = False
    result: _StandInOutcome = None
    try:
        # The call's context, so the stand-in's logs and spans belong to the call.
        # Its answer is checked, bounded and copied here too, inside the call's
        # time limit and off the event loop: the loop gets only the outcome.
        result = _stand_in_outcome(
            context.run(stand_in, arguments),
            result_limit_bytes,
            terminal_limit_bytes,
            inline_policy,
        )
    except BaseException:
        # Whatever it raised (TimeoutError, StopIteration, CancelledError,
        # SystemExit, KeyboardInterrupt) stays on this thread: the call gets one
        # fixed exception with no type or text, so it can't be read as a
        # deadline, a cancellation of the caller, or a reason to stop the run,
        # and the author's message (which may hold a secret it was handed)
        # reaches no result, event or log.
        raised = True
    finally:
        with _stand_in_lock:
            if abandoned.is_set():
                _abandoned_stand_ins -= 1
            hold.give_back()
            # Only now, under the lock the caller's timeout checks: a caller woken
            # by the answer finds this thread's share and slot already free.
            if raised:
                answer.set_exception(_StandInRaised())
            else:
                answer.set_result(result)


class _Hold:
    """One stand-in's process slot and session share, given back exactly once.

    Its thread gives them back when it ends; the caller gives them back if the
    thread can't be started. Should both happen (an interrupt inside
    ``Thread.start`` after the thread is running), the second does nothing.
    """

    __slots__ = ("given_back", "session_key")

    def __init__(self, session_key: str | None) -> None:
        self.session_key = session_key
        self.given_back = False

    def give_back(self) -> None:
        """Give back the slot and the share once; the caller holds ``_stand_in_lock``."""

        if self.given_back:
            return
        self.given_back = True
        _release_session_share(self.session_key)
        _stand_in_slots.release()


def _release_session_share(session_key: str | None) -> None:
    """Give back one of a session's stand-in threads; the caller holds ``_stand_in_lock``."""

    if session_key is None:
        return
    held = _held_by_session.get(session_key, 0) - 1
    if held > 0:
        _held_by_session[session_key] = held
    else:
        _held_by_session.pop(session_key, None)


def stand_in_result_limit(registered_tool: Any, projection_policy: Any) -> int:
    """The most a stand-in's answer may serialize to (its inline bound).

    The app's inline limit for tool results (its
    ``ArtifactExternalizingToolResultPolicy``'s ``max_inline_bytes``, else
    Cayu's default inline limit). A stand-in's answer is a typical result, not
    one to externalize, so anything larger fails the call instead. The tool's
    terminal payload limit, a second bound on another measure, is
    ``stand_in_terminal_limit``.
    """

    from cayu.tools.result_projection import (
        DEFAULT_TOOL_RESULT_MAX_INLINE_BYTES,
        ArtifactExternalizingToolResultPolicy,
    )

    inline = DEFAULT_TOOL_RESULT_MAX_INLINE_BYTES
    if (
        isinstance(projection_policy, ArtifactExternalizingToolResultPolicy)
        and projection_policy.max_inline_bytes is not None
    ):
        inline = projection_policy.max_inline_bytes
    return inline


def stand_in_terminal_limit(registered_tool: Any) -> int | None:
    """The tool's terminal payload limit, measured as the publisher measures it, if any."""

    from cayu.tools.catalogue import ToolExecutionContract

    return ToolExecutionContract.model_validate(
        registered_tool.execution_contract
    ).max_terminal_payload_bytes


def stand_in_inline_policy(projection_policy: Any) -> Any:
    """Whose inline thresholds a stand-in's answer must keep within.

    The app's ``ArtifactExternalizingToolResultPolicy`` if it has one, else
    Cayu's default one. A stand-in's answer is never projected, so it must
    already be a result that policy would leave inline; a custom projection
    policy is not applied to it, and it is held to Cayu's default limits.
    """

    from cayu.tools.result_projection import ArtifactExternalizingToolResultPolicy

    if isinstance(projection_policy, ArtifactExternalizingToolResultPolicy):
        return projection_policy
    return ArtifactExternalizingToolResultPolicy()


def _would_externalize(policy: Any, content: str) -> bool:
    """Whether ``policy`` would externalize ``content``, by projection's own measure."""

    return bool(content) and policy._exceeds_threshold(
        byte_count=len(content.encode("utf-8")),
        token_estimate=policy.estimate_tokens(content),
    )


#: The cheap count refuses before serializing only above this multiple of the bound,
#: well above its worst over-count of JSON values (1.25 times what is serialized).
_PRECOUNT_FACTOR = 2

#: What a stand-in's thread hands the call: its answer, the fixed result, or a failure.
_StandInOutcome = tuple[ToolResult, SimulationSource] | None


def _stand_in_outcome(
    result: object,
    limit_bytes: int,
    terminal_limit_bytes: int | None = None,
    inline_policy: Any = None,
) -> _StandInOutcome:
    """Check, bound and copy a stand-in's answer on its own thread; ``None`` is the fixed result.

    What is measured is what is published: the answer is serialized, a detached
    copy is built from those bytes (a nested model's own serializer can make
    them larger than its fields), and the copy is prepared by the publisher's
    own function (``tool_result_as_published``: reserved runtime fields
    stripped, an error with blank content given its fixed text). Only that
    prepared answer is measured, recorded as the call's outcome and returned,
    so the live call and its recovery publish the same terminal.

    Two bounds, two measures, and an answer is published only within both:
    its serialized size within ``limit_bytes`` (the inline bound), and its
    canonical durable size, measured by the publisher's own function, within
    ``terminal_limit_bytes`` (the tool's terminal payload limit), so the
    publisher never replaces it. A stand-in's answer is never projected, so it
    must also be one ``inline_policy`` would leave inline, by projection's own
    measure (its byte and token-estimate thresholds on the content): else it is
    too large here, instead of being externalized live and published inline
    by a recovery.

    Before that, two guards only bound the work, and refuse what the stand-in
    returned only above ``_PRECOUNT_FACTOR`` times the inline bound. A cheap
    count guards against serializing something enormous: in pure Python, it
    stops once it passes that multiple, and only then refuses without
    serializing. Over JSON values it never counts more than 1.25 times what
    pydantic writes (it writes a float's exponent with two digits, ``1e-09``
    for ``1e-9``; everything else it writes as pydantic does), so an answer it
    refuses always serializes above the bound; and as it never counts less
    than 0.71 times (``1e-05`` for ``0.00001``), what is serialized stays under
    2.8 times the bound. The serialized bytes are then held to the same
    multiple before anything is prepared from them. Preparing adds at most the
    fixed text of a blank error, so a guard can refuse an answer the bounds
    would publish only when more than half the bound is in fields the
    publisher strips, which no typical answer holds.
    """

    from cayu._validation import JsonUtf8SizeCounter

    if inspect.isawaitable(result):
        close = getattr(result, "close", None)
        if callable(close):
            close()
        return _failed_stand_in("stand_in_result_invalid")
    if result is None:
        return None
    if type(result) is not ToolResult:
        # Exactly a ToolResult: a subclass's own serializer is author code too.
        return _failed_stand_in("stand_in_result_invalid")
    counter = JsonUtf8SizeCounter(limit_bytes * _PRECOUNT_FACTOR)
    try:
        fits = counter.value(result)
    except Exception:
        return _failed_stand_in("stand_in_result_invalid")
    if counter.encountered_unsupported_value:
        return _failed_stand_in("stand_in_result_invalid")
    if not fits:
        return _failed_stand_in("stand_in_result_too_large", limit_bytes=limit_bytes)
    try:
        serialized = result.model_dump_json().encode("utf-8")
    except Exception:
        # Not serialisable as a tool result: never its detail.
        return _failed_stand_in("stand_in_result_invalid")
    if len(serialized) > limit_bytes * _PRECOUNT_FACTOR:
        # The same guard on the work as the count, for what it couldn't see (a
        # nested model's own serializer): nothing that large is prepared.
        return _failed_stand_in("stand_in_result_too_large", limit_bytes=limit_bytes)
    try:
        # A detached, validated copy built from the serialized bytes, so what
        # the stand-in's thread holds can't change it, then prepared exactly as
        # the publisher prepares it: what is measured, recorded and returned is
        # what is published, live or in recovery.
        answer = tool_result_as_published(ToolResult.model_validate_json(serialized))
        published = answer.model_dump_json().encode("utf-8")
    except Exception:
        return _failed_stand_in("stand_in_result_invalid")
    if len(published) > limit_bytes:
        return _failed_stand_in("stand_in_result_too_large", limit_bytes=limit_bytes)
    try:
        externalized = inline_policy is not None and _would_externalize(
            inline_policy, answer.content
        )
    except Exception:
        return _failed_stand_in("stand_in_result_invalid")
    if externalized:
        tokens = inline_policy.max_inline_token_estimate
        return _failed_stand_in(
            "stand_in_result_too_large",
            limit_bytes=limit_bytes,
            **({} if tokens is None else {"limit_tokens": tokens}),
        )
    if terminal_limit_bytes is not None:
        from cayu.runtime._tool_invocation.terminal import terminal_result_payload_bytes

        if terminal_result_payload_bytes(answer) > terminal_limit_bytes:
            return _failed_stand_in("stand_in_result_too_large", limit_bytes=terminal_limit_bytes)
    return answer, AUTHOR_STAND_IN


async def simulated_answer(
    call: SimulatedCall,
    tool: Tool,
    arguments: Mapping[str, Any],
    *,
    stand_in_trusted: bool,
    time_limit: float | None,
    result_limit_bytes: int,
    session_key: str | None = None,
    terminal_limit_bytes: int | None = None,
    inline_policy: Any = None,
) -> tuple[ToolResult, SimulationSource]:
    """Answer a simulated call production would run: its trusted stand-in, else the fixed result.

    A stand-in runs only when the fork's record names it and the enrolled
    controller still trusts it (``stand_in_trusted``), with a copy of the
    validated arguments, on a daemon thread of its own rather than the event
    loop, for at most ``time_limit`` seconds (the call's own limit, which
    enrollment requires). A thread can't be stopped: one that overruns keeps its
    thread until it returns, is counted (``stand_in_threads``) and logged, and
    the call fails as a simulated failure. While every thread is held, a later
    stand-in fails as ``stand_in_capacity`` without starting. One that raises,
    returns an awaitable or anything but a ``ToolResult`` or ``None`` fails the
    call too, without its detail. An answer larger than ``result_limit_bytes``
    (``stand_in_result_limit``), or one ``inline_policy``
    (``stand_in_inline_policy``) would externalize, fails as
    ``stand_in_result_too_large``: a stand-in's answer is never projected, so
    every path publishes the same bounded result and writes no artifact.
    """

    global _abandoned_stand_ins, _capacity_logged
    if not (call.stand_in and stand_in_trusted):
        return simulated_tool_result()
    stand_in = tool.stand_in
    loop = asyncio.get_running_loop()
    deadline = float("inf") if time_limit is None else loop.time() + time_limit
    with _stand_in_lock:
        over_share = (
            session_key is not None
            and _held_by_session.get(session_key, 0) >= STAND_IN_SESSION_SHARE
        )
        if session_key is not None and not over_share:
            _held_by_session[session_key] = _held_by_session.get(session_key, 0) + 1
            _share_logged.discard(session_key)
        log_share = over_share and session_key not in _share_logged
        if log_share and session_key is not None:
            _share_logged.add(session_key)
    if over_share:
        # This session's own stand-ins hold its share: the counts, which are
        # the process's, go to the log, once until one of its stand-ins starts
        # again; the call says only that there is none.
        if log_share:
            _logger.warning(
                "A session's stand-ins hold its share of the process's stand-in threads "
                "(%d of %d); its next simulated calls get a failed result until one returns.",
                STAND_IN_SESSION_SHARE,
                STAND_IN_CAPACITY,
            )
        return _failed_stand_in("stand_in_capacity")
    try:
        freed = await _free_slot(deadline)
    except BaseException:
        # Cancelled while waiting: the session's reservation goes back too.
        with _stand_in_lock:
            _release_session_share(session_key)
        raise
    if not freed:
        with _stand_in_lock:
            _release_session_share(session_key)
            abandoned = _abandoned_stand_ins
            log = not _capacity_logged
            _capacity_logged = True
        if log:
            _logger.warning(
                "Every stand-in thread is held by a stand-in that overran (%d of %d); "
                "simulated calls get a failed result until one returns.",
                abandoned,
                STAND_IN_CAPACITY,
            )
        # Never the process's counts, which are about other sessions' stand-ins.
        return _failed_stand_in("stand_in_capacity")
    with _stand_in_lock:
        _capacity_logged = False
    answer: Future[Any] = Future()
    # Running from the start, so waiting for it never cancels it out from under the thread.
    answer.set_running_or_notify_cancel()
    abandoned = threading.Event()
    hold = _Hold(session_key)
    try:
        copied = copy_json_value(dict(arguments), "arguments")
        threading.Thread(
            target=_run_stand_in,
            args=(
                stand_in,
                copied,
                contextvars.copy_context(),
                answer,
                abandoned,
                hold,
                result_limit_bytes,
                terminal_limit_bytes,
                inline_policy,
            ),
            name="cayu-stand-in",
            daemon=True,
        ).start()
    except BaseException as error:
        # No thread may run it, so nothing would give back what it took: the
        # process's slot and the session's share are returned here (once, if
        # an interrupt came after the thread had started after all).
        with _stand_in_lock:
            hold.give_back()
        if isinstance(error, RuntimeError):
            # The process can't start a thread now: no stand-in capacity.
            return _failed_stand_in("stand_in_capacity")
        raise
    try:
        # Not shielded: on timeout the waiting future is cancelled, so a late
        # result or exception from the thread is dropped, never logged unread.
        result = await asyncio.wait_for(
            asyncio.wrap_future(answer), max(0.0, deadline - loop.time())
        )
    except TimeoutError:
        # Only the deadline: a stand-in's own exception never crosses as itself.
        with _stand_in_lock:
            if not answer.done():
                abandoned.set()
                _abandoned_stand_ins += 1
            held = _abandoned_stand_ins
        _logger.warning(
            "A stand-in overran its call's time limit; its thread runs on (%d of %d held).",
            held,
            STAND_IN_CAPACITY,
        )
        return _failed_stand_in("stand_in_timed_out")
    except asyncio.CancelledError:
        # The caller was cancelled (a stand-in's own CancelledError never crosses):
        # the thread runs on and holds its slot until it returns, so count it.
        with _stand_in_lock:
            if not answer.done():
                abandoned.set()
                _abandoned_stand_ins += 1
        raise
    except _StandInRaised:
        return _failed_stand_in("stand_in_raised")
    # Already checked, bounded and copied on the stand-in's thread.
    return simulated_tool_result() if result is None else result


class SimulatedCallAnswerer(Protocol):
    """Answers a simulated call production would run (``ToolInvocation.answer_simulated_call``)."""

    def __call__(
        self,
        session: Session,
        simulated: SimulatedCall,
        tool_call: runtime_records.ToolCallRequest,
        registered_tool: runtime_records.RegisteredTool,
        *,
        planned: ToolPolicyResult | None,
        planned_evidence: ToolPolicyEvidence | None,
    ) -> Awaitable[tuple[ToolResult, SimulationSource]]: ...


def stand_in_trusted(session: Session, tool_name: str, trusted: Callable[[str], Any]) -> bool:
    """Whether the controller that owns ``session`` still trusts ``tool_name``'s stand-in.

    ``trusted`` maps a controller name to the stand-in tools it is enrolled with
    now. A fork keeps its stand-ins in its record; the host can withdraw trust
    at any time, and every path, recovery and the host's own resume included,
    then answers with the fixed result.
    """

    from cayu.sessions.fork_overlays import fork_overlay_record_from_metadata

    record = fork_overlay_record_from_metadata(session.metadata)
    return record is not None and tool_name in trusted(record.overlay.controller)


def simulated_tool_result() -> tuple[ToolResult, SimulationSource]:
    """The result of a simulated call production would run, and its source."""

    return (
        ToolResult(
            content=NOT_CARRIED_OUT_CONTENT,
            structured={"status": "simulated", "source": NOT_CARRIED_OUT},
        ),
        NOT_CARRIED_OUT,
    )


def is_simulated_terminal(event: Event) -> bool:
    """Whether ``event`` is a simulated call's terminal, whose hooks never run."""

    return (
        event.type
        in {EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED, EventType.TOOL_CALL_BLOCKED}
        and event.payload.get(SIMULATED_FIELD) is True
    )


__all__ = [
    "AUTHOR_STAND_IN",
    "BLOCKED",
    "NOT_CARRIED_OUT",
    "NOT_CARRIED_OUT_CONTENT",
    "POLICY_COVERAGE_FIELD",
    "SIMULATED_BY_FIELD",
    "SIMULATED_FIELD",
    "STAND_IN_CAPACITY",
    "PolicyCoverage",
    "SimulatedCall",
    "SimulationSource",
    "is_simulated_terminal",
    "session_simulated_tools",
    "session_stand_in_tools",
    "simulated_answer",
    "simulated_call",
    "simulated_in",
    "simulated_policy_result",
    "simulated_refusal",
    "simulated_tool_result",
    "stand_in_inline_policy",
    "stand_in_result_limit",
    "stand_in_threads",
    "stand_in_trusted",
]

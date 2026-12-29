"""Run a tool another tool declared, in a workspace the outer tool built.

A direct call passes a line of checks before its tool's code runs. Each one is asked again
here for the inner tool, passed through from the outer call, or not applicable;
``docs/runtime-contracts.md`` has the table and ``tests/core/test_tool_runs.py`` walks it.
The outer call keeps the only start, end and effect record.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterable, Mapping
from contextlib import aclosing, asynccontextmanager, suppress
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal, cast

from cayu._exception_groups import exception_tree_contains
from cayu._task_wait import await_shielded_task_outcome, redeliver_task_cancellation
from cayu._validation import canonical_durable_json_bytes, copy_durable_json_object
from cayu._work_areas import WorkArea, relate_areas
from cayu._workspace_mutation import (
    WorkspaceMutationProcessFence,
    WorkspaceMutationSettlementError,
)
from cayu.approvals.tools import PendingPlannedToolRun
from cayu.deadlines import current_execution_deadline
from cayu.events import Event, EventType
from cayu.execution_profiles import EXECUTION_PROFILE_FINGERPRINT_FIELD
from cayu.runtime import _approval_support as approval_support
from cayu.runtime import _runtime_records as runtime_records
from cayu.runtime import _tool_execution as tool_execution
from cayu.runtime import _tool_results as tool_results
from cayu.runtime._fork_refusals import FORK_ALLOWANCE_REFUSAL
from cayu.runtime._fork_simulation import session_simulated_tools
from cayu.runtime._invocation_secrets import InnerSecretTracker, InvocationSecretTracker
from cayu.runtime._tool_invocation.admission import (
    ToolInvocationAdmission,
    _taint_labels_for_source_tool,
)
from cayu.runtime._tool_invocation.context import _runner, _workspace
from cayu.runtime._tool_invocation.evidence import InvocationEvidence
from cayu.runtime._tool_invocation.hooks import (
    ToolInvocationHooks,
    _BeforeToolCallResolution,
    _private_argument_short_circuit_result,
)
from cayu.runtime._tool_invocation.place_fields import outer_context_fields
from cayu.runtime._tool_invocation.planned_runs import same_run
from cayu.runtime._tool_invocation.resources import ToolInvocationCall, bind_resource_handles
from cayu.tools._invocation_lifetime import (
    has_live_tool_invocation,
    run_time_left_for_call,
    tool_invocation_lifetime,
)
from cayu.tools._resources import (
    InvocationWorkspaceMutationOwner,
    invocation_artifact_store_handle,
)
from cayu.tools._runner import _InvocationInteractiveProcesses, invocation_interactive_processes
from cayu.tools._terminal_bounds import (
    redact_tool_result_with,
    terminal_payload_limit,
    tool_result_payload_bytes,
)
from cayu.tools.base import (
    ToolContext,
    ToolEffect,
    ToolResult,
    _bind_place_tool_invocation_authority,
)
from cayu.tools.catalogue import ToolExecutionContract
from cayu.tools.policy import (
    TAINT_LABELS_METADATA_KEY,
    ToolPolicyDecision,
    ToolPolicyResult,
)
from cayu.tools.tool_runs import ToolPlace, ToolPlaceUnsettledError
from cayu.vaults import SecretRedactor

_PROCESS_SIGNALS = (GeneratorExit, KeyboardInterrupt, SystemExit)


@dataclass
class _PlaceRecord:
    """What one tool did in one place, for the outer call's terminal event."""

    place: str
    workspace_id: str | None
    tool: str
    runs: int = 0
    refused: int = 0


def _place_payload(place: ToolPlace, tool_name: str) -> dict[str, Any]:
    """The place an event names, and the tool that works there."""

    workspace_id = getattr(place.workspace, "id", None)
    return {"name": place.name, "workspace_id": workspace_id, "tool": tool_name}


def _areas(*holders: Any) -> list[WorkArea]:
    return [area for holder in holders if holder is not None for area in holder._work_areas()]


def session_place_refusal(
    place: ToolPlace, registered_environment: runtime_records.RegisteredEnvironment | None
) -> str | None:
    """Why a tool that changes files may not work in ``place``, or None when it may.

    The session's own are the workspace and runner its tools get, and the workspace its
    binding copies from and back to.
    """

    if registered_environment is None:
        return None
    bound = registered_environment.bound_workspace
    own = [_workspace(registered_environment), _runner(registered_environment)]
    if bound is not None:
        own += [bound.workspace, bound.source_workspace, bound.runner]
    own = [holder for holder in own if holder is not None]
    if any(part is holder for part in (place.workspace, place.runner) for holder in own):
        relation, reason = "same", None
    else:
        relation, reason = relate_areas(_areas(*own), _areas(place.workspace, place.runner))
    if relation == "separate":
        return None
    if relation == "unknown":
        return (
            "Cayu can't tell whether this place is apart from the session's own workspace and "
            f"runner: {reason}."
        )
    shares = {
        "same": "this place is the session's own workspace or runner",
        "inside": "this place lies inside the session's own workspace",
        "containing": "this place holds the session's own workspace",
    }[relation]
    return f"{shares}; pass another place."


@dataclass(frozen=True)
class _Refused:
    """A run no code answered for; the result tells the outer tool why."""

    result: ToolResult


@dataclass(frozen=True)
class _Answer:
    """One run's result before its size is checked, and where it came from.

    ``redactor`` holds the secrets the result may name. ``said`` completes "<tool> ...".
    """

    result: ToolResult
    redactor: SecretRedactor
    said: str


_RAN = "ran and may have changed something, but its result was dropped"
_NOT_RUN = "did not run: a before_tool_call hook answered for it, and that answer was dropped"
_REFUSED = "did not run: it was refused, and the reason was dropped"


class PlaceToolRuns:
    """One call's inner tools: admission, execution, settlement and record."""

    def __init__(
        self,
        *,
        call: ToolInvocationCall,
        context: ToolContext,
        admission: ToolInvocationAdmission,
        hooks: ToolInvocationHooks,
        evidence: InvocationEvidence,
        secret_scope: InvocationSecretTracker,
        request_metadata: dict[str, Any],
        taint_labels: Iterable[str],
        anchor_event: Event,
        fork_call_refused: Callable[..., Awaitable[bool]],
        secret_resolution_scope: Literal["static", "dynamic", "unknown"],
        approved_runs: tuple[PendingPlannedToolRun, ...] = (),
    ) -> None:
        self._call = call
        self._context = context
        self._admission = admission
        self._hooks = hooks
        self._evidence = evidence
        self._secret_scope = secret_scope
        self._request_metadata = request_metadata
        self._call_taint_labels = frozenset(taint_labels)
        self._brought_in: dict[str, set[str]] = {}
        self._anchor_event = anchor_event
        self._fork_call_refused = fork_call_refused
        self._secret_resolution_scope = secret_resolution_scope
        self._tools = {tool.name: tool for tool in call.registered_tool.runs_tools}
        self._keys: set[str] = set()
        self._approved_runs = {run.key: run for run in approved_runs}
        self._asked_as_approved: set[str] = set()
        self._active: dict[asyncio.Future[None], asyncio.Task[Any] | None] = {}
        self._ended = False
        self._unsettled_after_end: ToolPlaceUnsettledError | None = None
        self._records: dict[tuple[str, str | None, str], _PlaceRecord] = {}
        self.command_refused = False

    # -- What the outer call's terminal event says ------------------------------------

    def payload_fields(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if self._records:
            payload["places"] = [dict(vars(record)) for record in self._records.values()]
        not_made = [
            {"key": run.key, "place": run.place, "tool": run.tool_name}
            for key, run in self._approved_runs.items()
            if key not in self._asked_as_approved
        ]
        if not_made:
            payload["approved_runs_not_made"] = not_made
        return payload

    # -- Lifetime ---------------------------------------------------------------------

    @asynccontextmanager
    async def lifetime(self) -> AsyncIterator[None]:
        """Stop the runs the outer tool left behind before its call ends."""

        try:
            yield
        except BaseException as exc:
            self._cancel_left_behind()
            if not exception_tree_contains(exc, _PROCESS_SIGNALS):
                await self._join_left_behind()
            raise
        self._cancel_left_behind()
        await self._join_left_behind()
        if self._unsettled_after_end is not None:
            raise self._unsettled_after_end

    def _cancel_left_behind(self) -> None:
        self._ended = True
        for task in self._active.values():
            if task is not None:
                task.cancel()

    async def _join_left_behind(self) -> None:
        if not self._active:
            return
        outcome = await await_shielded_task_outcome(
            asyncio.ensure_future(asyncio.wait(tuple(self._active)))
        )
        if outcome.cancellation is not None:
            await redeliver_task_cancellation(
                outcome.cancellation_requests_consumed, cancellation=outcome.cancellation
            )
            raise outcome.cancellation

    # -- One run ----------------------------------------------------------------------

    async def run(
        self, tool_name: str, arguments: Mapping[str, Any], place: ToolPlace, key: str
    ) -> ToolResult:
        self._require_live()
        if not isinstance(place, ToolPlace):
            raise TypeError("at must be a ToolPlace.")
        inner = self._tools.get(tool_name)
        if inner is None:
            raise PermissionError(
                f"This tool may not run {tool_name!r}; add it to the tool's runs_tools."
            )
        if type(key) is not str or not key.strip():
            raise ValueError("key must be a nonblank string.")
        if key in self._keys:
            raise ValueError(f"key {key!r} already names a run of this call; pass another key.")
        if inner.workspace_mutation:
            shared = session_place_refusal(place, self._call.registered_environment)
            if shared is not None:
                raise PermissionError(f"{tool_name} can change files, and {shared}")
        self._keys.add(key)
        # The model asked for the outer tool; its name for it, and a grant, stay with that.
        call = runtime_records.ToolCallRequest(
            id=self._call.effective_tool_call.id,
            name=tool_name,
            arguments=copy_durable_json_object(dict(arguments), "arguments"),
        )
        approved = self._approved_runs.get(key)
        if approved is not None and same_run(approved, inner.name, call.arguments, place.name, key):
            self._asked_as_approved.add(key)
        settled = asyncio.get_running_loop().create_future()
        self._active[settled] = asyncio.current_task()
        try:
            from cayu.resource_access import _runtime_owned_store_access

            # Policies and hooks run outside the tool body's store restrictions, as they
            # do for a direct call.
            async with _runtime_owned_store_access():
                admitted = await self._admit(inner, call, place, key)
            if isinstance(admitted, _Refused):
                answer = _Answer(admitted.result, self._secret_scope.redactor, _REFUSED)
            else:
                self._bring_in_taint(inner, key)
                if isinstance(admitted, ToolResult):
                    answer = _Answer(admitted, self._secret_scope.redactor, _NOT_RUN)
                else:
                    answer = await self._execute(inner, admitted, place, key)
            # Every result leaves here, whoever gave it.
            return self._within_bound(inner, answer)
        finally:
            del self._active[settled]
            settled.set_result(None)

    def _taint_labels(self, *, but: str | None = None) -> set[str]:
        """The session's labels and those runs brought in, ``but`` the run of that key."""

        brought_in = (labels for key, labels in self._brought_in.items() if key != but)
        return set(self._call_taint_labels).union(*brought_in)

    def _bring_in_taint(self, inner: runtime_records.RegisteredTool, key: str) -> None:
        """Taint the runs that follow with what ``inner`` may have read.

        Every admitted run passes here before its tool starts or its hook's answer goes back,
        however it ends then. A refusal reads nothing, as for a direct call.
        """

        self._brought_in[key] = _taint_labels_for_source_tool(
            self._call.registered_agent, inner.name, policy_result=None
        )

    def _require_live(self) -> None:
        if self._ended or not has_live_tool_invocation(self._context):
            raise RuntimeError("ctx.tools runs tools only during its own tool call.")
        if self._secret_scope.sealed:
            raise RuntimeError(
                "This call's own tool already published output, which closed its secret "
                "scope; no other tool can run in it."
            )

    def _record(self, tool_name: str, place: ToolPlace) -> _PlaceRecord:
        key = (place.name, getattr(place.workspace, "id", None), tool_name)
        return self._records.setdefault(key, _PlaceRecord(*key))

    def _refusal(
        self,
        tool_name: str,
        place: ToolPlace,
        reason: str,
        *,
        decision: ToolPolicyDecision = ToolPolicyDecision.DENY,
        metadata: dict[str, Any] | None = None,
    ) -> _Refused:
        self._record(tool_name, place).refused += 1
        reason = f"{tool_name} was refused in {place.name}: {reason}"
        return _Refused(
            tool_execution.blocked_tool_result(
                ToolPolicyResult(decision=decision, reason=reason, metadata=metadata or {}),
                reason=reason,
            )
        )

    async def _admit(
        self,
        inner: runtime_records.RegisteredTool,
        call: runtime_records.ToolCallRequest,
        place: ToolPlace,
        key: str,
    ) -> runtime_records.ToolCallRequest | ToolResult | _Refused:
        """Ask the checks a direct call of ``inner`` passes; a hook may answer instead of it."""

        session = self._call.session
        agent = self._call.registered_agent
        exposure = self._call.tool_exposure
        refuse = partial(self._refusal, inner.name, place)
        if inner.name in agent.proposal_tool_names:
            return refuse("the agent holds it as proposal-only.")
        if (
            exposure is not None
            and inner.name in agent.tools
            and inner.name not in exposure.tool_names
        ):
            return refuse("the agent may not use it in this request.")
        if inner.name in session_simulated_tools(session):
            return refuse("this fork simulates it.")
        if await self._fork_call_refused(session, agent, inner.name):
            return refuse(FORK_ALLOWANCE_REFUSAL)

        public = (
            self._secret_resolution_scope == "static"
            and inner.publish_arguments
            and self._call.registered_tool.publish_arguments
        )
        decided = await self._authorize(inner, call, place, key, public=public)
        if decided is not None:
            return decided
        resolution = _BeforeToolCallResolution(arguments=deepcopy(call.arguments))
        redactor = self._secret_scope.redactor
        hook_events = self._hooks.before_call(
            session=session,
            registered_agent=agent,
            registered_environment=self._call.registered_environment,
            tool_call=call,
            anchor_event=self._anchor_event,
            task_id=self._call.task_id,
            resolution=resolution,
            redactor=redactor,
            output_redactor=redactor,
            execution_profile=self._call.execution_profile,
            invocation_context=self._call.invocation_context,
            quarantine_output=not public,
        )
        # A policy or a hook may swallow the cancellation its call's end sent, so each step
        # looks again before it starts the next one.
        async with aclosing(cast("AsyncGenerator[Event, None]", hook_events)) as events:
            self._require_live()
            async for event in events:
                # Yielded with the call's runner evidence before its terminal event.
                self._evidence.runner_events.append(event)
                self._require_live()
        if resolution.block_reason is not None:
            return refuse(
                resolution.block_reason if public else "a before_tool_call hook blocked it."
            )
        if resolution.short_circuit_result is not None:
            if public:
                return resolution.short_circuit_result
            return _private_argument_short_circuit_result(resolution.short_circuit_result)
        # Python container equality conflates JSON booleans with numbers.
        if canonical_durable_json_bytes(
            resolution.arguments, "modified_arguments"
        ) != canonical_durable_json_bytes(call.arguments, "arguments"):
            call = runtime_records.ToolCallRequest(
                id=call.id, name=call.name, arguments=resolution.arguments
            )
            decided = await self._authorize(inner, call, place, key, public=public, again=True)
            if decided is not None:
                return decided
        return call

    async def _authorize(
        self,
        inner: runtime_records.RegisteredTool,
        call: runtime_records.ToolCallRequest,
        place: ToolPlace,
        key: str,
        *,
        public: bool,
        again: bool = False,
    ) -> _Refused | None:
        self._require_live()
        decided = await self._admission.authorize(
            session=self._call.session,
            registered_agent=self._call.registered_agent,
            registered_environment=self._call.registered_environment,
            tool_call=call,
            request_metadata=self._request_metadata,
            taint_labels=self._taint_labels(),
            tool_round_id=self._call.tool_round_identity.tool_round_id,
            reauthorization=again,
            inner_tool=inner,
            place=place,
            may_hold=True,
        )
        asks = inner.tool.approval_reason
        if decided.decision is ToolPolicyDecision.ALLOW and asks is None:
            return None
        if decided.decision is ToolPolicyDecision.DENY:
            if decided.metadata.get("reason") != "invalid_arguments":
                decided = approval_support.public_policy_denial_result(
                    secret_resolution_scope="static" if public else "unknown",
                    policy_result=decided,
                    publish_arguments=public,
                    tool_schema=inner.schema,
                )
            return self._refusal(
                inner.name,
                place,
                tool_execution.policy_denial_reason(decided),
                metadata=decided.metadata,
            )
        approved = self._approved_runs.get(key)
        if (
            approved is not None
            and same_run(approved, inner.name, call.arguments, place.name, key)
            and self._taint_labels() <= set(approved.taint_labels)
        ):
            return None
        if decided.decision is ToolPolicyDecision.HOLD:
            outer = self._call.registered_tool.name
            return self._refusal(
                inner.name,
                place,
                "a person has to approve it first, and a tool run by another tool can't wait for "
                f"that. Make the tool policy hold the call of {outer} instead, and allow "
                f"{inner.name} when {outer} runs it. Or let {outer} name this run in planned_runs.",
                decision=ToolPolicyDecision.REQUIRE_APPROVAL,
            )
        return self._refusal(
            inner.name,
            place,
            "it needs a person's approval, and this call's approval doesn't cover it. A tool "
            "names such runs in planned_runs before its call starts; when they depend on what "
            "the call finds, end the call and let the model make another one.",
            decision=ToolPolicyDecision.REQUIRE_APPROVAL,
        )

    def _inner_context(
        self,
        inner: runtime_records.RegisteredTool,
        place: ToolPlace,
        key: str,
        secret_scope: InnerSecretTracker,
        owner: InvocationWorkspaceMutationOwner,
        unconfirmed_stops: set[_InvocationInteractiveProcesses],
    ) -> ToolContext:
        """Build the inner tool's context field by field; ``place_fields`` says from where."""

        outer = self._context
        workspace_id = getattr(place.workspace, "id", None)
        material = "\x00".join((self._call.idempotency_key, key, inner.name))
        idempotency_key = "tool-place-" + hashlib.sha256(material.encode()).hexdigest()
        workspace, runner = bind_resource_handles(
            workspace=place.workspace,
            runner=place.runner,
            secret_scope=secret_scope,
            mutation_owner=owner,
            observe_runner_execution=partial(
                self._evidence.observe_runner,
                place=_place_payload(place, inner.name),
            ),
            publish_arguments=(
                inner.publish_arguments and self._call.registered_tool.publish_arguments
            ),
            unconfirmed_stops=unconfirmed_stops,
        )
        from_outer = outer_context_fields()
        # Not ``outer.metadata``: a person's answer to the outer call is no answer to this run.
        metadata = tool_execution.context_metadata(
            request_metadata=self._request_metadata,
            tool_call_id=self._call.tool_call.id,
            approval_id=None,
            idempotency_key=idempotency_key,
            tool_effect=inner.effect,
        )
        if taint_labels := self._taint_labels(but=key):
            metadata[TAINT_LABELS_METADATA_KEY] = sorted(taint_labels)
        if self._call.execution_profile is not None:
            metadata[EXECUTION_PROFILE_FINGERPRINT_FIELD] = self._call.execution_profile.fingerprint
        context = ToolContext(
            # ``__dict__``: reading ``knowledge_store`` as an attribute counts as taking it.
            **{name: outer.__dict__[name] for name in from_outer if not name.startswith("_")},
            artifact_store=invocation_artifact_store_handle(
                outer._runtime_artifact_store_authority,
                redactor_snapshot_provider=secret_scope.snapshot,
                capture_observer=secret_scope.record_ambiguous_output_capture,
            ),
            invocation_secret_redactor=lambda: secret_scope.redactor,
            invocation_secret_snapshot_provider=secret_scope.snapshot,
            invocation_secret_capture_observer=secret_scope.record_ambiguous_output_capture,
            max_terminal_payload_bytes=self._result_bound(inner),
            workspace_id=workspace_id,
            workspace=workspace,
            runner=runner,
            idempotency_key=idempotency_key,
            metadata=metadata,
        )
        for name in from_outer:
            if name.startswith("_"):
                setattr(context, name, getattr(outer, name))
        context._runtime_workspace_authority = place.workspace
        return context

    async def _execute(
        self,
        inner: runtime_records.RegisteredTool,
        call: runtime_records.ToolCallRequest,
        place: ToolPlace,
        key: str,
    ) -> _Answer:
        await self._require_start_allowed()
        if inner.effect is not ToolEffect.NONE:
            try:
                await self._record_place(EventType.TOOL_PLACE_STARTED, inner, place, key)
                # The write waited, so what allowed the start may have ended meanwhile.
                await self._require_start_allowed()
            except (Exception, asyncio.CancelledError):
                await self._record_not_started(inner, place, key)
                raise
        # Nothing is awaited between those checks and the tool's own code.
        fence = WorkspaceMutationProcessFence()
        # A tool that only reads may still start a command, and the place can be reused or
        # discarded only once that command is known to have stopped.
        owner = InvocationWorkspaceMutationOwner(on_settlement_unproven=fence.fail_closed)
        secret_scope = InnerSecretTracker(self._secret_scope)
        stops: set[_InvocationInteractiveProcesses] = set()
        context = self._inner_context(inner, place, key, secret_scope, owner, stops)
        _bind_place_tool_invocation_authority(
            context,
            self._context,
            tool_name=inner.name,
            arguments=call.arguments,
            secret_publication_sealer=secret_scope.seal_for_publication,
        )
        left = run_time_left_for_call(self._context)
        stops_at = None if left is None else asyncio.get_running_loop().time() + left
        record = self._record(inner.name, place)
        record.runs += 1
        raised: BaseException | None = None
        try:
            with tool_invocation_lifetime(context, run_time_stops_at=stops_at):
                async with invocation_interactive_processes(context.runner):
                    try:
                        result = await inner.tool.run(context, call.arguments)
                    except BaseException as exc:
                        raised = exc
                        raise
        except BaseException as exc:
            if exception_tree_contains(exc, _PROCESS_SIGNALS):
                owner.seal_and_transfer_pending()
            else:
                await self._settle(place, owner, fence, stops, exc, raised)
            raise
        await self._settle(place, owner, fence, stops, None, None)
        result = tool_results.validate_tool_result(result)
        said = _RAN
        if context._policy_denial_for(inner.tool) is not None:
            # The command policy refused before anything started.
            record.runs -= 1
            record.refused += 1
            self.command_refused = True
            self._brought_in.pop(key, None)
            said = _REFUSED
            if inner.effect is not ToolEffect.NONE:
                await self._record_not_started(inner, place, key)
        receipt = dict(result.structured or {})
        if receipt.get("idempotency_key") == context.idempotency_key:
            # A receipt names its call, and the outer tool may return this result as its own:
            # the call's terminal event takes no key but the call's.
            del receipt["idempotency_key"]
            result = result.model_copy(update={"structured": receipt})
        return _Answer(result, secret_scope.redactor, said)

    async def _require_start_allowed(self) -> None:
        from cayu.resource_access import require_dispatch

        await require_dispatch()
        current_execution_deadline().require_admission("tool")
        self._require_live()

    async def _record_place(
        self,
        event_type: EventType,
        inner: runtime_records.RegisteredTool,
        place: ToolPlace,
        key: str,
    ) -> None:
        from cayu.resource_access import _runtime_owned_store_access

        async with _runtime_owned_store_access():
            await self._evidence.record_place(
                event_type,
                place=_place_payload(place, inner.name),
                key=key,
                effect=inner.effect,
            )

    async def _record_not_started(
        self, inner: runtime_records.RegisteredTool, place: ToolPlace, key: str
    ) -> None:
        """Take back a recorded start. If that can't be stored, the place reads as touched."""

        with contextlib.suppress(Exception):
            await self._record_place(EventType.TOOL_PLACE_NOT_STARTED, inner, place, key)

    def _result_bound(self, inner: runtime_records.RegisteredTool) -> int:
        """The outer tool usually returns this result, inside its own bound."""

        bound = terminal_payload_limit(
            ToolExecutionContract.model_validate(
                inner.execution_contract
            ).max_terminal_payload_bytes
        )
        return min(bound, self._context.max_terminal_payload_bytes or bound)

    def _within_bound(self, inner: runtime_records.RegisteredTool, answer: _Answer) -> ToolResult:
        """The result, or what a direct call's bound leaves of it: whether the tool ran."""

        limit = self._result_bound(inner)
        result, redactor = answer.result, answer.redactor
        # Measured as it will be published: a placeholder can be longer than its secret.
        measured = redact_tool_result_with(redactor, result) if redactor.has_values else result
        size = tool_result_payload_bytes(measured)
        if size <= limit:
            return result
        outer_name = self._call.registered_tool.name
        ask = "Ask for less at a time" if answer.said == _RAN else "Make it shorter"
        whose = outer_name if limit == self._context.max_terminal_payload_bytes else inner.name
        return ToolResult(
            content=(
                f"{inner.name} {answer.said}: it has {size} bytes, and {whose} allows {limit}. "
                f"{ask}, or raise max_terminal_payload_bytes of {whose}."
            ),
            structured={
                "error": "tool_result_too_large",
                "tool": inner.name,
                "result_bytes": size,
                "max_result_bytes": limit,
            },
            is_error=True,
        )

    async def _settle(
        self,
        place: ToolPlace,
        owner: InvocationWorkspaceMutationOwner,
        fence: WorkspaceMutationProcessFence,
        stops: set[_InvocationInteractiveProcesses],
        primary: BaseException | None,
        raised: BaseException | None,
    ) -> None:
        """Wait for every write and process of one run, or say the place can't be trusted.

        ``primary`` is what ended the run, and ``raised`` what the tool's own code raised: a
        stop that failed after the code returned is the place's failure and no one's cause.
        """

        unsettled = False
        try:
            await owner.seal_and_wait()
        except (Exception, BaseExceptionGroup) as exc:
            unsettled = exception_tree_contains(exc, (WorkspaceMutationSettlementError,))
            if not unsettled and primary is None:
                raise
        if unsettled:
            # A runner may finish stopping a command after it answered. The session's own
            # environment waits for that before its next use; the place waits here.
            with suppress(WorkspaceMutationSettlementError):
                await fence.wait_until_available()
                unsettled = False
        for stop in tuple(stops):
            stop.release_if_confirmed()
        if not unsettled and not stops:
            return
        error = ToolPlaceUnsettledError(place.name)
        if self._ended:
            self._unsettled_after_end = error
        if primary is not None and exception_tree_contains(primary, (asyncio.CancelledError,)):
            # Cancellation stays what the caller sees; it still learns about the place.
            primary.add_note(str(error))
            return
        raise error from raised
